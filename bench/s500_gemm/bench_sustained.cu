// Sustained f16 / bf16 GEMM timing on a power-capped card (docs/benchmarks.md section 270): each GEMM runs back to back for SECONDS
// (default 3) per round, so the clocks settle at the power cap as they do in a prefill; prints ms per launch, TFLOPS, the mean SM clock and
// power (NVML, 20 ms samples) and the energy per launch. Operands look like a checkpoint's: Gaussian bf16 weights, f32-Gaussian
// activations rounded to the MMA's type.
// Build one binary per kernel variant (see run.sh): KFILE (the kernel file), K, N, H_CFG, DUAL, H_SK..., or -DCUBLAS for cuBLASLt.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda.h>
#include <nvml.h>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <cmath>
#include <atomic>
#include <thread>
#include <vector>
#include <algorithm>
#include <chrono>
#ifdef CUBLAS
#include <cublasLt.h>
#endif
#define K GK
#define N GN
#ifndef Y_STRIDE
#define Y_STRIDE GN
#endif
#ifndef M_ROWS
#define M_ROWS 2048
#endif
#ifndef CUBLAS
#if DUAL
#define H_EPI2(a, b) ((a) / (1.0f + __expf(-(a))) * (b))
#endif
#include KFILE
#define BLOCK_THREADS H_THREADS
#ifndef GRID
#define GRID 0
#endif
#endif
// bf = round to bf16 first; out16 = 1: store as bf16, 0: as f16.
__global__ void fill(unsigned short* p, size_t n, unsigned seed, float sigma, int bfRound, int storeBf)
{
    for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
    {
        unsigned x = (unsigned)i * 2654435761u + seed; x ^= x >> 13; x *= 0x5bd1e995u; x ^= x >> 15; x *= 0x27d4eb2du; x ^= x >> 15;
        unsigned y = x * 1664525u + 1013904223u; y ^= y >> 16; y *= 0x45d9f3bu; y ^= y >> 16;
        float u = (x + 1.0f) / 4294967808.0f, v = y / 4294967296.0f;
        float g = sigma * sqrtf(-2.0f * logf(u)) * cosf(6.2831853f * v);
        unsigned b = __float_as_uint(g);
        if (bfRound) { b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u; }
        if (storeBf) { b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u; p[i] = (unsigned short)(b >> 16); }
        else { __half h = __float2half(__uint_as_float(b)); p[i] = *(unsigned short*)&h; }
    }
}
static std::atomic<bool> s_run{false};
static double s_mhz, s_watt; static int s_n;
int main(int argc, char** argv)
{
    const double seconds = getenv("SECONDS_") ? atof(getenv("SECONDS_")) : 3.0;
    const int rounds = argc > 1 ? atoi(argv[1]) : 1;
    const char* name = argc > 2 ? argv[2] : "gemm";
#ifndef BF16
#define BF16 0
#endif
    const int members = DUAL ? 2 : 1;
    size_t M = getenv("ROWS") ? atoi(getenv("ROWS")) : M_ROWS;
    unsigned short *x, *w, *w2; float* y;
    cudaMalloc(&x, M * K * 2); cudaMalloc(&w, (size_t)N * K * 2); cudaMalloc(&w2, (size_t)N * K * 2); cudaMalloc(&y, M * N * 4);
#ifdef CUBLAS
    const int bf = 1;
#else
    const int bf = BF16;
#endif
    fill<<<1024, 256>>>(x, M * K, 1, 1.0f, 0, bf); fill<<<1024, 256>>>(w, (size_t)N * K, 2, 0.01f, 1, bf); fill<<<1024, 256>>>(w2, (size_t)N * K, 3, 0.01f, 1, bf);
#ifdef CUBLAS
    cublasLtHandle_t h; cublasLtCreate(&h); void* ws; size_t wsSize = 64 << 20; cudaMalloc(&ws, wsSize);
    cublasLtMatmulDesc_t op; cublasLtMatrixLayout_t la, lb, ld;
    cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F);
    cublasOperation_t tA = CUBLAS_OP_T, tB = CUBLAS_OP_N;
    cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &tA, sizeof(tA)); cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &tB, sizeof(tB));
    cublasLtMatrixLayoutCreate(&la, CUDA_R_16BF, K, N, K); cublasLtMatrixLayoutCreate(&lb, CUDA_R_16BF, K, M, K);
    cublasLtMatrixLayoutCreate(&ld, CUBLAS_OUT, N, M, N);
    cublasLtMatmulPreference_t pref; cublasLtMatmulPreferenceCreate(&pref);
    cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsSize, sizeof(wsSize));
    cublasLtMatmulHeuristicResult_t res; int found = 0;
    if (cublasLtMatmulAlgoGetHeuristic(h, op, la, lb, ld, ld, pref, 1, &res, &found) || !found) { printf("no algo\n"); return 1; }
    float alpha = 1, beta = 0;
    auto launch = [&] { cublasLtMatmul(h, op, &alpha, w, la, x, lb, &beta, y, ld, y, ld, &res.algo, ws, wsSize, 0); };
#else
    HParams p = {};
    p.x = (unsigned char*)x; p.w = (unsigned char*)w; p.y = y; p.T = (unsigned)M;
#if DUAL
    p.w2 = (unsigned char*)w2;
#endif
#if H_TMA
    auto enc = [&](void* map, void* base, size_t rows, int box) {
        cuuint64_t dims[2] = { (cuuint64_t)K * 2, rows }, strides[1] = { (cuuint64_t)K * 2 }; cuuint32_t boxd[2] = { (cuuint32_t)(128), (cuuint32_t)box }, es[2] = { 1, 1 };
        CUtensorMap tm; auto st = cuTensorMapEncodeTiled(&tm, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, base, dims, strides, boxd, es, CU_TENSOR_MAP_INTERLEAVE_NONE,
            CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B, CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        if (st) printf("encode %d\n", (int)st); memcpy(map, &tm, 128); };
    enc(&p.mx, x, M, H_BM); enc(&p.mw, w, N, H_BOUT);
#if DUAL
    enc(&p.mw2, w2, N, H_BOUT);
#endif
#endif
    const int tilesX = (int)((M + H_BM - 1) / H_BM), tilesY = (N + H_BOUT - 1) / H_BOUT;
    dim3 grid(tilesX, tilesY);
#if H_SK
    int sms; cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, 0);
    const int g = GRID ? GRID : std::max(tilesX, sms / tilesX * tilesX);
    grid = dim3(g);
    cudaMalloc(&p.part, (size_t)g * H_BM * H_BN * 4); cudaMalloc(&p.flags, (size_t)g * 4); cudaMemset(p.flags, 0, (size_t)g * 4);
#endif
#if H_TMA && !H_SK
    int slots; cudaDeviceGetAttribute(&slots, cudaDevAttrMultiProcessorCount, 0);
    grid = dim3(std::min(GRID ? GRID : slots, tilesX * tilesY));
#endif
    const int shared = H_STAGES * H_STAGE_BYTES + 64;
    cudaFuncSetAttribute(gemm_f16_native, cudaFuncAttributeMaxDynamicSharedMemorySize, shared);
    auto launch = [&] { gemm_f16_native<<<grid, BLOCK_THREADS, shared>>>(p); };
#endif
    launch();
    if (auto e = cudaDeviceSynchronize()) { printf("%s: launch failed %s\n", name, cudaGetErrorString(e)); return 1; }
#ifndef CUBLAS
    if (!BF16) {   // spot check against the host
        std::vector<unsigned short> xr(K), wr(K), wr2(K); double worst = 0; float* yy = y;
        for (int q = 0; q < 24; q++) { size_t t = (q * 911u + 5) % M, n = ((size_t)q * 7919u + 3) % N; float got;
            cudaMemcpy(xr.data(), x + t * K, K * 2, cudaMemcpyDeviceToHost); cudaMemcpy(wr.data(), w + n * K, K * 2, cudaMemcpyDeviceToHost); cudaMemcpy(wr2.data(), w2 + n * K, K * 2, cudaMemcpyDeviceToHost);
            auto h2f = [](unsigned short v) { __half h; memcpy(&h, &v, 2); return (double)__half2float(h); };
            double a = 0, b = 0; for (int k = 0; k < K; k++) { a += h2f(xr[k]) * h2f(wr[k]); b += h2f(xr[k]) * h2f(wr2[k]); }
            double want = DUAL ? a / (1 + exp(-a)) * b : a;
            cudaMemcpy(&got, yy + t * Y_STRIDE + n, 4, cudaMemcpyDeviceToHost); worst = std::max(worst, fabs(got - want)); }
        if (!(worst < 1e-4)) printf("%s: WRONG by %g\n", name, worst);
    }
#endif
    nvmlInit(); nvmlDevice_t dev; nvmlDeviceGetHandleByIndex(0, &dev);
    for (int r = 0; r < rounds; r++)
    {
        auto batch = [&](int n) { auto t = std::chrono::steady_clock::now(); for (int i = 0; i < n; i++) { launch(); } cudaDeviceSynchronize(); return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count(); };
        const double one = batch(50) / 50;
        const int n = std::max(1, (int)(0.1 / one));
        for (double t = 0; t < std::min(1.0, seconds); t += batch(n)) { }
        s_run = true; s_mhz = s_watt = 0; s_n = 0;
        unsigned long long e0, e1; nvmlDeviceGetTotalEnergyConsumption(dev, &e0);
        std::thread mon([&] { while (s_run) { unsigned c = 0, pw = 0; nvmlDeviceGetClockInfo(dev, NVML_CLOCK_SM, &c); nvmlDeviceGetPowerUsage(dev, &pw); s_mhz += c; s_watt += pw / 1000.0; s_n++; std::this_thread::sleep_for(std::chrono::milliseconds(20)); } });
        double t = 0; long c = 0;
        while (t < seconds) { t += batch(n); c += n; }
        nvmlDeviceGetTotalEnergyConsumption(dev, &e1);
        s_run = false; mon.join();
        printf("%-28s %.3f ms  %4.0f TFLOPS  %4.0f MHz  %3.0f W  %.1f mJ/launch  %.2f pJ/FLOP\n", name, t / c * 1e3, 2.0 * M * N * K * members / (t / c) / 1e12, s_mhz / s_n, s_watt / s_n, (double)(e1 - e0) / c, (double)(e1 - e0) * 1e9 / (2.0 * M * N * K * members * c));
        fflush(stdout);
    }
}
