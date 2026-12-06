// #1957 harness: times attn_decode_native.cu alone (Qwen3-8B shape, paged f16 cache, the macros the engine compiles it with at 64 rows,
// dumped with SHARPLIGHT_CUDA_DUMP_SOURCE) at T rows x L keys, L2 flushed before every launch.
// build (repository root): nvcc -O3 -gencode arch=compute_120,code=sm_120 -Ibench/results/s1957 -DMACROS='"qwen3_8b_t64.h"' \
//   -DKFILE='"../../../src/Sharplight.Shaders/Kernels/attn_decode_native.cu"' bench/results/s1957/decode_harness.cu -o /tmp/ndh
// run: /tmp/ndh T L [shuffle pages 1] [reps 50] [output file] [grid z 1]   (L / 16 pages per row must fit PAGE_MB: add -DPAGE_MB=256
// by editing the macro file for 16 x 4,096; key splits: raise DEC_ONE_RANGE_WG / DEC_TARGET_WG there and pass the split count as grid z)
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#include <random>
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include MACROS
#include KFILE

#define CK(x) do { cudaError_t e = (x); if (e != cudaSuccess) { printf("%s:%d %s\n", __FILE__, __LINE__, cudaGetErrorString(e)); exit(1); } } while (0)

int main(int argc, char** argv)
{
    int T = argc > 1 ? atoi(argv[1]) : 64;
    int L = argc > 2 ? atoi(argv[2]) : 1792;
    int shuffle = argc > 3 ? atoi(argv[3]) : 1;
    int reps = argc > 4 ? atoi(argv[4]) : 50;
    const char* outPath = argc > 5 ? argv[5] : nullptr;
    int nPages = std::max(8192, T * ((L + PAGE_BS - 1) / PAGE_BS));
    size_t cacheElems = (size_t)nPages * PAGE_BS * HKV * D;
    std::vector<__half> hk(cacheElems), hv(cacheElems);
    std::mt19937 rng(1);
    std::normal_distribution<float> nd(0.0f, 1.0f);
    for (size_t i = 0; i < cacheElems; i++) { hk[i] = __float2half(nd(rng)); hv[i] = __float2half(nd(rng)); }
    std::vector<float> hq((size_t)T * HQ * D);
    for (auto& x : hq) x = nd(rng) * 2.0f;
    int pagesPer = (L + PAGE_BS - 1) / PAGE_BS;
    std::vector<int> perm(nPages);
    for (int i = 0; i < nPages; i++) perm[i] = i;
    if (shuffle) std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int> pages((size_t)T * PAGE_MB, 0), seq((size_t)T * 4, 0);
    for (int t = 0; t < T; t++)
    {
        for (int b = 0; b < pagesPer; b++) pages[(size_t)t * PAGE_MB + b] = perm[t * pagesPer + b];
        seq[t * 4] = t; seq[t * 4 + 1] = L - 1; seq[t * 4 + 2] = t; seq[t * 4 + 3] = 0;
    }
    __half *dk, *dv; float *dq, *dout, *dpart; int *dpages, *dseq; unsigned *darr;
    CK(cudaMalloc(&dk, cacheElems * 2)); CK(cudaMalloc(&dv, cacheElems * 2));
    CK(cudaMalloc(&dq, hq.size() * 4)); CK(cudaMalloc(&dout, hq.size() * 4)); CK(cudaMalloc(&dpart, hq.size() * 4 * 70));
    CK(cudaMalloc(&dpages, pages.size() * 4)); CK(cudaMalloc(&dseq, seq.size() * 4)); CK(cudaMalloc(&darr, 1 << 20));
    CK(cudaMemcpy(dk, hk.data(), cacheElems * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dv, hv.data(), cacheElems * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dq, hq.data(), hq.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dpages, pages.data(), pages.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(dseq, seq.data(), seq.size() * 4, cudaMemcpyHostToDevice));
    NdParams p{};
    p.q = dq; p.kc = (const unsigned short*)dk; p.vc = (const unsigned short*)dv; p.o = dout; p.part = dpart; p.sinks = nullptr; p.rt = nullptr;
    p.seq = dseq; p.runs = nullptr; p.pages = dpages; p.arrivals = darr; p.T = T; p.row0 = 0;
    int ns = argc > 6 ? atoi(argv[6]) : 1;
    dim3 grid(ND_GROUPS, T, ns), block(ND_THREADS);
    // flush buffer to evict L2 between reps
    char* flush; size_t fl = 256 << 20; CK(cudaMalloc(&flush, fl));
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    float best = 1e9, sum = 0; int n = 0;
    for (int r = 0; r < reps + 3; r++)
    {
        CK(cudaMemsetAsync(flush, r, fl));
        cudaEventRecord(e0);
        attn_decode_native<<<grid, block>>>(p);
        cudaEventRecord(e1);
        CK(cudaEventSynchronize(e1));
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        if (r >= 3) { best = std::min(best, ms); sum += ms; n++; }
    }
    CK(cudaGetLastError());
    double bytes = (double)T * L * HKV * D * 2 * 2;
    printf("T=%d L=%d shuffle=%d: min %.1f us, mean %.1f us, %.3f TB/s (mean)\n", T, L, shuffle, best * 1e3, sum / n * 1e3, bytes / (sum / n * 1e-3) / 1e12);
    std::vector<float> ho(hq.size());
    CK(cudaMemcpy(ho.data(), dout, ho.size() * 4, cudaMemcpyDeviceToHost));
    if (outPath) { FILE* f = fopen(outPath, "wb"); fwrite(ho.data(), 4, ho.size(), f); fclose(f); }
    double cs = 0; for (float x : ho) cs += x; printf("checksum %.6f\n", cs);
    return 0;
}
