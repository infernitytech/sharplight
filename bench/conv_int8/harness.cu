// Stand-alone harness for conv_int8.cu (#1724 / #1789): driven by run.py (shape macros, NB = batch, KFILE = the kernel file).
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <vector>
#include <cmath>
#include KFILE
#ifndef CI8_A_BYTES
#define CI8_A_BYTES 0
#endif
#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("CUDA %s line %d\n", cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
static uint32_t rs = 12345; static int rnd(int lo, int hi) { rs = rs * 1664525u + 1013904223u; return lo + (int)((rs >> 8) % (uint32_t)(hi - lo + 1)); }
int main()
{
    const int N = NB, M = N * HO * WO;
    std::vector<int8_t> x((size_t)N * H * W * CP), w((size_t)O * KP, 0);
    for (auto& v : x) v = (int8_t)rnd(-128, 127);
    for (int o = 0; o < O; o++) for (int t = 0; t < KH * KW; t++) for (int c = 0; c < C; c++) w[(size_t)o * KP + t * CP + c] = (int8_t)rnd(-128, 127);
    std::vector<float> sc(O), bi(O);
    for (int o = 0; o < O; o++) { sc[o] = 1.0f / 64 / (1 + o % 7); bi[o] = rnd(-100, 100) * 0.25f; }
    int8_t *dx, *dw, *dy8; float *ds, *db, *dy; int* part; unsigned* arr;
    CK(cudaMalloc(&dx, x.size())); CK(cudaMalloc(&dw, w.size())); CK(cudaMalloc(&ds, O * 4)); CK(cudaMalloc(&db, O * 4));
    CK(cudaMalloc(&dy, (size_t)M * O * 4)); CK(cudaMalloc(&dy8, (size_t)M * O)); CK(cudaMalloc(&part, (size_t)SPLIT * M * O * 4 + 16));
    const int tiles = (M + CI8_BM - 1) / CI8_BM * ((O + CI8_BN - 1) / CI8_BN);
    CK(cudaMalloc(&arr, tiles * 4)); CK(cudaMemset(arr, 0, tiles * 4));
    CK(cudaMemcpy(dx, x.data(), x.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(ds, sc.data(), O * 4, cudaMemcpyHostToDevice)); CK(cudaMemcpy(db, bi.data(), O * 4, cudaMemcpyHostToDevice));
    Ci8Params p{}; p.x = dx; p.w = dw; p.scale = ds; p.bias = db; p.y = dy; p.part = part; p.arrivals = arr; p.y8 = dy8; p.n = N;
    const int smem = CI8_A_BYTES + CI8_STAGES * CI8_STAGE_BYTES;
    CK(cudaFuncSetAttribute(conv_int8, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
    dim3 grid((M + CI8_BM - 1) / CI8_BM, (O + CI8_BN - 1) / CI8_BN, SPLIT);
    conv_int8<<<grid, CI8_THREADS, smem>>>(p); CK(cudaDeviceSynchronize());
    std::vector<float> y((size_t)M * O); std::vector<int8_t> y8((size_t)M * O);
    CK(cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost)); CK(cudaMemcpy(y8.data(), dy8, y8.size(), cudaMemcpyDeviceToHost));
    int bad = 0;
    for (int m = 0; m < M; m += 5)
    {
        int n = m / (HO * WO), r = m % (HO * WO), oh = r / WO, ow = r % WO;
        for (int o = 0; o < O; o++)
        {
            long s = 0;
            for (int kh = 0; kh < KH; kh++) for (int kw = 0; kw < KW; kw++)
            {
                int ih = oh * SH - PH + kh * DH, iw = ow * SW - PW + kw * DW;
                if (ih < 0 || ih >= H || iw < 0 || iw >= W) continue;
                const int8_t* xp = &x[(((size_t)n * H + ih) * W + iw) * CP]; const int8_t* wp = &w[(size_t)o * KP + (kh * KW + kw) * CP];
                for (int c = 0; c < CP; c++) s += xp[c] * wp[c];
            }
            float ref = (float)s * sc[o] + bi[o];
            float got = CI8_Y ? y[((size_t)n * O + o) * HO * WO + r] : ref;
            float code = fminf(fmaxf(rintf(got), -128.f), 127.f);
            if (fabsf(got - ref) > 1e-3f * fmaxf(1.f, fabsf(ref)) || abs(y8[(size_t)m * O + o] - (int)code) > 1) { if (bad++ < 0) printf("bad m %d o %d got %f ref %f\n", m, o, got, ref); }
        }
    }
    uint64_t h1 = 1469598103934665603ull, h2 = h1;
    for (size_t i = 0; i < y.size(); i++) { uint32_t b; memcpy(&b, &y[i], 4); h1 = (h1 ^ b) * 1099511628211ull; h2 = (h2 ^ (uint8_t)y8[i]) * 1099511628211ull; }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1); float best = 1e9f;
    for (int round = 0; round < 10; round++)
    {
        cudaEventRecord(e0);
        for (int i = 0; i < 200; i++) conv_int8<<<grid, CI8_THREADS, smem>>>(p);
        cudaEventRecord(e1); CK(cudaEventSynchronize(e1)); float ms; cudaEventElapsedTime(&ms, e0, e1); best = fminf(best, ms * 1000 / 200);
    }
    printf("%.2f us  smem %d  grid %dx%dx%d  bad %d  hash %016llx %016llx\n", best, smem, grid.x, grid.y, grid.z, bad, (unsigned long long)h1, (unsigned long long)h2);
    return bad != 0;
}
