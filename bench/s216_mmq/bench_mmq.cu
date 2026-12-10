// Harness of gemm_mmq_native.cu (#216): random Q4_K / Q5_K / Q6_K / Q8_0R (MQN_FMT 8) weights and q8_1 activations, checked against a naive double-precision
// reference kernel (NOREF=1: timing only), timed as the minimum of REPS launches with L2 flushed before each.
// nvcc -O3 -gencode arch=compute_89,code=sm_89 -std=c++17 -DMQN_FMT=4 -DK=12288 -DN=4096 -DTT=2048 \
//   -DKFILE='"../../src/Sharplight.Shaders/Kernels/gemm_mmq_native.cu"' bench_mmq.cu -o b && ./b
// -DLAYERS=n: also the sustained time of n weight copies launched back to back (no flush; a decode step's weight stream).
// -DMQN_SK=1 [-DSKG=g]: the stream-K form on g blocks (default: the SM count; #1959). -DMQN_SK=2: its pieces summed by each tile's
// owner (#2477; also with -DMQN_MULTI, every member's split 1).
// -DMQN_FMT=61|62 -DMQN_ZINT=1: Q4Z_G32 / Q4Z_G128 (AWQ / GPTQ int4, integer zero points; #1959); 161: Q4Z_G32C (#2344's compact blocks).
// -DMQN_WPAIR=2 -DMQN_RWN=4: weights copied in step pairs (#2361: Q4Z_G32 / Q4Z_G32C; #2405: Q4_K / Q5_K / Q4Z_G128).
// -DMQN_FMT=161 with the pair ring on even MQN_RWN takes block slots (#2386, MQN_WBLK); -DMQN_WBLK=0: the steps' 6-chunk windows.
// -DMQN_DUAL=1 -DMQN_Y8=1: the dual form's q8_1 rows, checked byte for byte against quantize_q8_1's arithmetic on its f32 output.
// -DMQN_DUAL=1: the gate / up form (two matrices, SiLU(a) * b in the store); -DMQN_SPLIT=s: K split; -DMQN_BM=64; -DMQN_RAW=0: Q4_K's / Q5_K's
// staged form (-DMQN_RXN=2|3: activation stages of the raw ring). WARMUP launches (200) bring the GPU to its sustained clock first; "cycles per block" (SM clock64 of each block, minimum
// over REPS) is the clock-independent figure to compare forms by. bench/results/s189/harness.sh A/Bs forms over several shapes.
// -DMQN_MULTI=3 -DMULTI_O1=4096 -DMULTI_O2=5120 -DMQN_S0=1 -DMQN_S1=4 -DMQN_S2=4 -DMQN_SPLIT=4 -DN=6144: the q / k / v form over the
// rows of one N-row matrix, printing each member's hash; -DWROWS=6144 -DWROW0=4096 -DN=1024 runs the single form on rows
// [WROW0, WROW0 + N) of the same WROWS-row weights, whose hash must equal that member's.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cstring>
#include <vector>
#include <algorithm>
#include <cuda_runtime.h>
#include <cuda_fp16.h>

#ifndef TT
#define TT 2048
#endif
#ifndef REPS
#define REPS 20
#endif
#ifndef WARMUP
#define WARMUP 200
#endif
#ifndef LAYERS
#define LAYERS 0
#endif
#define Y_STRIDE N
#ifndef WROWS
#define WROWS N
#endif
#ifndef WROW0
#define WROW0 0
#endif
#if MQN_FMT == 4
#define BLOCK_BYTES 144
#elif MQN_FMT == 5
#define BLOCK_BYTES 176
#elif MQN_FMT == 6
#define BLOCK_BYTES 210
#endif
#if MQN_FMT == 61
// Q4Z_G32 (#1959): rows of 20-byte blocks { f16 d; f16 z; u8 qs[16] } per 32 values.
#define ROW_BYTES ((unsigned long long)(K / 32) * 20)
#elif MQN_FMT == 62
// Q4Z_G128 (#1959): rows of 68-byte blocks { f16 d; f16 z; u8 qs[64] } per 128 values.
#define ROW_BYTES ((unsigned long long)(K / 128) * 68)
#elif MQN_FMT == 161
// Q4Z_G32C (#2344, #2361): rows of 148-byte blocks { u8 qs[4][16]; f16 d[8]; u8 z[4]; u8 qs[4][16] } per 256 values.
#define ROW_BYTES ((unsigned long long)(K / 256) * 148)
#elif MQN_FMT == 8
// Q8_0R: [K/32 f16 scales][K int8 codes] per row.
#define ROW_BYTES ((unsigned long long)K / 16 + K)
#else
#define ROW_BYTES ((unsigned long long)(K / 256) * BLOCK_BYTES)
#endif
#define MQN_EPI2(a, b) ((a) / (1.0f + expf(-(a))) * (b))
// SM cycles of every block (thread 0, clock64), summed: a time measure independent of the clock the GPU runs at.
__device__ unsigned long long mqCycles;
#define MQN_PROBE_BEGIN const long long probe0_ = clock64();
#define MQN_PROBE_END if (threadIdx.x == 0) { atomicAdd(&mqCycles, (unsigned long long)(clock64() - probe0_)); }
#include KFILE

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); exit(1); } } while (0)

// Dequantized weight value k of a row (double).
__device__ double wval(const unsigned char* row, int k)
{
#if MQN_FMT == 4 || MQN_FMT == 5
    const unsigned char* b = row + (k / 256) * BLOCK_BYTES;
    const int j = (k % 256) / 32, l = k % 32;
    const double d = __half2float(*(const __half*)b), dmin = __half2float(*(const __half*)(b + 2));
    const unsigned char* q = b + 4;
    int sc, m;
    if (j < 4)
    {
        sc = q[j] & 63;
        m = q[j + 4] & 63;
    }
    else
    {
        sc = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
#if MQN_FMT == 4
    const unsigned char c = b[16 + (j / 2) * 32 + l];
    const int v = (j & 1) ? (c >> 4) : (c & 0xF);
#else
    // Q5_K: qh[32] at 16 (bit j of byte l is value l's fifth bit in sub-block j), qs[128] at 48.
    const unsigned char c = b[48 + (j / 2) * 32 + l];
    const int v = ((j & 1) ? (c >> 4) : (c & 0xF)) | (((b[16 + l] >> j) & 1) << 4);
#endif
    return d * sc * v - dmin * m;
#elif MQN_FMT == 61
    const unsigned char* b = row + (k / 32) * 20;
    const int i = k % 32;
    const int q = i < 16 ? (b[4 + i] & 0xF) : (b[4 + i - 16] >> 4);
    return (double)__half2float(*(const __half*)b) * (q - (double)__half2float(*(const __half*)(b + 2)));
#elif MQN_FMT == 161
    const unsigned char* b = row + (k / 256) * 148;
    const int g = (k % 256) / 32, i = k % 32;
    const unsigned char* c = b + 16 * g + (g >= 4 ? 20 : 0);
    const int q = i < 16 ? (c[i] & 0xF) : (c[i - 16] >> 4);
    const int z = (b[80 + g / 2] >> (4 * (g & 1))) & 0xF;
    return (double)__half2float(*(const __half*)(b + 64 + 2 * g)) * (q - z);
#elif MQN_FMT == 62
    const unsigned char* b = row + (k / 128) * 68;
    const int run = (k % 128) / 32, i = k % 32;
    const unsigned char c = b[4 + 16 * run + i % 16];
    const int q = i < 16 ? (c & 0xF) : (c >> 4);
    return (double)__half2float(*(const __half*)b) * (q - (double)__half2float(*(const __half*)(b + 2)));
#elif MQN_FMT == 8
    return (double)__half2float(*(const __half*)(row + (k / 32) * 2)) * (signed char)row[K / 16 + k];
#else
    const unsigned char* b = row + (k / 256) * 210;
    const int i = k % 256, h = i / 128, r = i % 128, quarter = r / 32, l = r % 32;
    const unsigned char* ql = b + h * 64;
    const unsigned char* qh = b + 128 + h * 32;
    const signed char* sc = (const signed char*)(b + 192 + h * 8);
    int q;
    if (quarter == 0) q = (ql[l] & 0xF) | (((qh[l] >> 0) & 3) << 4);
    else if (quarter == 1) q = (ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4);
    else if (quarter == 2) q = (ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4);
    else q = (ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4);
    const double d = __half2float(*(const __half*)(b + 208));
    return d * sc[quarter * 2 + l / 16] * (q - 32);
#endif
}

__global__ void reference(const unsigned char* x, const unsigned char* w, const unsigned char* w1, double* y, int T)
{
    const int n = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (n >= N)
    {
        return;
    }

    const signed char* xq = (const signed char*)(x + (size_t)t * MQN_QROW);
    const float2* xd = (const float2*)(x + (size_t)t * MQN_QROW + K);
    double s0 = 0, s1 = 0;
    for (int k = 0; k < K; k++)
    {
        const double xv = (double)xd[k / 32].x * xq[k];
        s0 += xv * wval(w + (size_t)n * ROW_BYTES, k);
        if (w1)
        {
            s1 += xv * wval(w1 + (size_t)n * ROW_BYTES, k);
        }
    }
    y[(size_t)t * N + n] = w1 ? s0 / (1.0 + exp(-s0)) * s1 : s0;
}

static unsigned rng = 12345;
static unsigned rnd()
{
    rng = rng * 1664525u + 1013904223u;
    return rng >> 8;
}

static void make_weights(std::vector<unsigned char>& w)
{
    for (auto& b : w)
    {
        b = (unsigned char)rnd();
    }
    for (size_t r = 0; r < (size_t)WROWS; r++)
    {
#if MQN_FMT == 8
        for (int b = 0; b < K / 32; b++)
        {
            __half d = __float2half(0.0005f + (rnd() % 1000) * 1e-6f);
            memcpy(w.data() + r * ROW_BYTES + b * 2, &d, 2);
        }
#elif MQN_FMT == 61 || MQN_FMT == 62
        // Integer zero points 0..15 (GPTQ / AWQ; MQN_ZINT).
        const int group = MQN_FMT == 61 ? 32 : 128, bytes = MQN_FMT == 61 ? 20 : 68;
        for (int b = 0; b < K / group; b++)
        {
            __half d = __float2half(0.0005f + (rnd() % 1000) * 1e-6f), z = __float2half((float)(rnd() % 16));
            memcpy(w.data() + r * ROW_BYTES + b * bytes, &d, 2);
            memcpy(w.data() + r * ROW_BYTES + b * bytes + 2, &z, 2);
        }
#elif MQN_FMT == 161
        // Random codes and zero nibbles (integer zero points 0..15 by construction), f16 group scales.
        for (int sb = 0; sb < K / 256; sb++)
        {
            for (int g = 0; g < 8; g++)
            {
                __half d = __float2half(0.0005f + (rnd() % 1000) * 1e-6f);
                memcpy(w.data() + r * ROW_BYTES + sb * 148 + 64 + 2 * g, &d, 2);
            }
        }
#else
        for (int sb = 0; sb < K / 256; sb++)
        {
            unsigned char* b = w.data() + r * ROW_BYTES + sb * BLOCK_BYTES;
#if MQN_FMT == 4 || MQN_FMT == 5
            __half d = __float2half(0.001f + (rnd() % 1000) * 1e-6f), dm = __float2half(0.002f + (rnd() % 1000) * 1e-6f);
            memcpy(b, &d, 2);
            memcpy(b + 2, &dm, 2);
#else
            __half d = __float2half(0.0005f + (rnd() % 1000) * 1e-6f);
            memcpy(b + 208, &d, 2);
#endif
        }
#endif
    }
}

int main()
{
    const int T = TT;
    const size_t xbytes = (size_t)T * MQN_QROW, wbytes = (size_t)WROWS * ROW_BYTES;
    std::vector<unsigned char> hx(xbytes), hw(wbytes), hw1(wbytes);
    for (int t = 0; t < T; t++)
    {
        signed char* q = (signed char*)(hx.data() + (size_t)t * MQN_QROW);
        float2* d = (float2*)(hx.data() + (size_t)t * MQN_QROW + K);
        for (int b = 0; b < K / 32; b++)
        {
            int sum = 0;
            for (int i = 0; i < 32; i++)
            {
                q[b * 32 + i] = (signed char)((int)(rnd() % 255) - 127);
                sum += q[b * 32 + i];
            }
            d[b].x = 0.01f + (rnd() % 1000) * 1e-5f;
            d[b].y = d[b].x * sum;
        }
    }
    make_weights(hw);
    make_weights(hw1);
    unsigned char *x, *w, *w1, *flush;
    float *y, *part;
    double* yr;
    mq_u32* arrivals;
    const size_t yn = (size_t)T * N;
    CK(cudaMalloc(&x, xbytes));
    CK(cudaMalloc(&w, wbytes));
    CK(cudaMalloc(&w1, wbytes));
    CK(cudaMalloc(&y, yn * 4));
    CK(cudaMalloc(&yr, yn * 8));
    // (MQN_SK: one slot of 256 threads x MQN_FM x MQN_FN float4 per block, at most 256 blocks.)
    CK(cudaMalloc(&part, std::max((size_t)(MQN_SPLIT > 1 ? MQN_SPLIT : 1) * T * MQN_PN * 4, (size_t)256 * 256 * MQN_FM * MQN_FN * 16)));
    CK(cudaMalloc(&arrivals, 1 << 20));
    CK(cudaMemset(arrivals, 0, 1 << 20));
    CK(cudaMalloc(&flush, 256 << 20));
    CK(cudaMemcpy(x, hx.data(), xbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w, hw.data(), wbytes, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(w1, hw1.data(), wbytes, cudaMemcpyHostToDevice));

    MqnParams p{};
    p.x = x;
    p.w = w + (size_t)WROW0 * ROW_BYTES;
    p.y = y;
#if MQN_MULTI
    // Members' outputs: dense rows of their widths, stored one after the other in y ([T][O1] | [T][O2 - O1] | [T][N - O2]).
    p.w_1 = w + (size_t)MULTI_O1 * ROW_BYTES;
    p.y_1 = y + (size_t)T * MULTI_O1;
#if MQN_MULTI > 2
    p.w_2 = w + (size_t)MULTI_O2 * ROW_BYTES;
    p.y_2 = y + (size_t)T * MULTI_O2;
#endif
#endif
#if MQN_DUAL
    p.w_1 = w1;
#endif
#if MQN_Y8
    unsigned char* y8;
    CK(cudaMalloc(&y8, (size_t)T * (N + N / 4)));
    p.y8 = y8;
#endif
    p.part = part;
    p.arrivals = arrivals;
    p.T = T;
#ifndef SMEM
#define SMEM MQN_SMEM_BYTES
#endif
    CK(cudaFuncSetAttribute(gemm_mmq_native, cudaFuncAttributeMaxDynamicSharedMemorySize, SMEM));
#if MQN_MULTI && !MQN_SK
    dim3 grid((T + MQN_BM - 1) / MQN_BM, MQN_U0 + MQN_U1 + MQN_C2 * MQN_S2, 1);
#elif MQN_SK
    // Stream-K (#1959): SKG blocks (default: the SMs) share all tiles' K steps.
    int skg = 0;
    CK(cudaDeviceGetAttribute(&skg, cudaDevAttrMultiProcessorCount, 0));
#ifdef SKG
    skg = SKG;
#endif
    dim3 grid(1, skg, 1);
#else
    dim3 grid((T + MQN_BM - 1) / MQN_BM, (MQN_PN + 127) / 128, MQN_SPLIT);
#endif
    cudaFuncAttributes fa;
    CK(cudaFuncGetAttributes(&fa, gemm_mmq_native));
    printf("regs %d local %zu smem %d grid %u x %u x %u\n", fa.numRegs, fa.localSizeBytes, (int)SMEM, grid.x, grid.y, grid.z);

    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    // Warm-up: an idle GPU takes a few hundred ms to reach its boost clock (the first binary of a series timed ~5 % slow).
    for (int r = 0; r < WARMUP; r++)
    {
        gemm_mmq_native<<<grid, MQN_THREADS, SMEM>>>(p);
    }
    CK(cudaDeviceSynchronize());
    float best = 1e30f;
    unsigned long long bestCycles = ~0ull;
    for (int r = 0; r < REPS; r++)
    {
        const unsigned long long zero = 0;
        CK(cudaMemcpyToSymbol(mqCycles, &zero, 8));
        CK(cudaMemsetAsync(flush, r, 256 << 20));
        CK(cudaEventRecord(e0));
        gemm_mmq_native<<<grid, MQN_THREADS, SMEM>>>(p);
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        CK(cudaGetLastError());
        float ms;
        CK(cudaEventElapsedTime(&ms, e0, e1));
        best = fminf(best, ms);
        unsigned long long cyc;
        CK(cudaMemcpyFromSymbol(&cyc, mqCycles, 8));
        bestCycles = cyc < bestCycles ? cyc : bestCycles;
    }
    // Sustained (#1959): LAYERS weight copies (w and w1 of the same contents) back to back, as in a decode step, µs per launch.
    float sustained = 0.0f;
#if LAYERS > 0
    {
        std::vector<unsigned char*> lw(LAYERS), lw1(LAYERS);
        for (int l = 0; l < LAYERS; l++)
        {
            CK(cudaMalloc(&lw[l], wbytes));
            CK(cudaMalloc(&lw1[l], wbytes));
            CK(cudaMemcpy(lw[l], hw.data(), wbytes, cudaMemcpyHostToDevice));
            CK(cudaMemcpy(lw1[l], hw1.data(), wbytes, cudaMemcpyHostToDevice));
        }
        MqnParams q = p;
        sustained = 1e30f;
        for (int pass = 0; pass < 5; pass++)
        {
            CK(cudaEventRecord(e0));
            for (int i = 0; i < 4 * LAYERS; i++)
            {
                q.w = lw[i % LAYERS] + (size_t)WROW0 * ROW_BYTES;
#if MQN_DUAL
                q.w_1 = lw1[i % LAYERS];
#endif
#if MQN_MULTI
                q.w_1 = lw[i % LAYERS] + (size_t)MULTI_O1 * ROW_BYTES;
#if MQN_MULTI > 2
                q.w_2 = lw[i % LAYERS] + (size_t)MULTI_O2 * ROW_BYTES;
#endif
#endif
                gemm_mmq_native<<<grid, MQN_THREADS, SMEM>>>(q);
            }
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float ms;
            CK(cudaEventElapsedTime(&ms, e0, e1));
            sustained = fminf(sustained, ms * 1e3f / (4 * LAYERS));
        }
        for (int l = 0; l < LAYERS; l++)
        {
            CK(cudaFree(lw[l]));
            CK(cudaFree(lw1[l]));
        }
    }
#endif
    printf("sustained %.1f us per launch (%d weight copies back to back)\n", sustained, LAYERS);
    const double ops = (MQN_DUAL ? 4.0 : 2.0) * T * (double)N * K;
    printf("FMT %d K %d N %d T %d dual %d split %d: %.1f us  %.1f TOPS\n", MQN_FMT, K, N, T, MQN_DUAL, MQN_SPLIT, best * 1e3, ops / (best * 1e-3) * 1e-12);
    printf("cycles per block %.0f (kcycles per K step %.3f)\n", (double)bestCycles / (grid.x * grid.y * grid.z),
        (double)bestCycles / (grid.x * grid.y * grid.z) / (K / 128 / MQN_SPLIT) * 1e-3);

#if !NOREF
    reference<<<dim3((N + 127) / 128, T), 128>>>(x, w + (size_t)WROW0 * ROW_BYTES, MQN_DUAL ? w1 : nullptr, yr, T);
    CK(cudaDeviceSynchronize());
    std::vector<float> hy(yn);
    std::vector<double> hr(yn);
    CK(cudaMemcpy(hy.data(), y, yn * 4, cudaMemcpyDeviceToHost));
#if MQN_MULTI
    {
        // Per-member hashes, then the members' rows interleaved back into [T][N] for the reference check.
        const size_t o[4] = { 0, MULTI_O1, MQN_MULTI > 2 ? MULTI_O2 : N, N };
        std::vector<float> all(yn);
        for (int m = 0; m < MQN_MULTI; m++)
        {
            const size_t nm = o[m + 1] - o[m];
            const float* src = hy.data() + (size_t)T * o[m];
            unsigned long long h = 1469598103934665603ull;
            for (size_t i = 0; i < (size_t)T * nm; i++)
            {
                unsigned u;
                memcpy(&u, &src[i], 4);
                h = (h ^ u) * 1099511628211ull;
            }
            printf("member %d (rows %zu..%zu) hash %016llx\n", m, o[m], o[m + 1], h);
            for (int t = 0; t < T; t++)
            {
                memcpy(all.data() + (size_t)t * N + o[m], src + (size_t)t * nm, nm * 4);
            }
        }
        hy = all;
    }
#endif
    CK(cudaMemcpy(hr.data(), yr, yn * 8, cudaMemcpyDeviceToHost));
    double se = 0, sr = 0, mx = 0;
    for (size_t i = 0; i < yn; i++)
    {
        const double e = hy[i] - hr[i];
        se += e * e;
        sr += hr[i] * hr[i];
        mx = fmax(mx, fabs(e));
    }
    const double rel = sqrt(se / sr);
    printf("check: relative rms %.3e, max abs %.3e (rms %.3e) %s\n", rel, mx, sqrt(sr / yn), rel < 1e-5 ? "OK" : "FAIL");
    // Bitwise fingerprint of the output (compare kernels that must agree exactly).
    unsigned long long h = 1469598103934665603ull;
    for (size_t i = 0; i < yn; i++)
    {
        unsigned u;
        memcpy(&u, &hy[i], 4);
        h = (h ^ u) * 1099511628211ull;
    }
    printf("hash %016llx\n", h);
#if MQN_Y8
    {
        const size_t rb = N + N / 4;
        std::vector<unsigned char> h8((size_t)T * rb);
        CK(cudaMemcpy(h8.data(), y8, h8.size(), cudaMemcpyDeviceToHost));
        size_t bad = 0;
        for (int t = 0; t < T; t++)
        {
            for (int b = 0; b < N / 32; b++)
            {
                const float* v = hy.data() + (size_t)t * N + b * 32;
                float a = 0.0f;
                for (int i = 0; i < 32; i++)
                {
                    a = fmaxf(a, fabsf(v[i]));
                }
                const volatile float d = a / 127.0f;
                const volatile float id = d > 0.0f ? 1.0f / d : 0.0f;
                int sum = 0;
                for (int i = 0; i < 32; i++)
                {
                    const volatile float sv = v[i] * id;
                    const int q = (int)roundf(sv);
                    sum += q;
                    bad += (signed char)h8[(size_t)t * rb + b * 32 + i] != q;
                }
                float2 sc;
                memcpy(&sc, h8.data() + (size_t)t * rb + N + b * 8, 8);
                const volatile float ds = d * (float)sum;
                bad += memcmp(&sc.x, (const void*)&d, 4) != 0 || memcmp(&sc.y, (const void*)&ds, 4) != 0;
            }
        }
        printf("y8: %zu mismatches %s\n", bad, bad == 0 ? "OK" : "FAIL");
    }
#endif
#endif
    return 0;
}
