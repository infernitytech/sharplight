// Copy-only model of gemm_kq_native's weight stream: blocks of 64 rows (row stride RB bytes), K range split SPLIT ways, per step each row's
// window of W 16-byte chunks (STEPB bytes per step) by cp.async into a STAGES ring, no compute.
#include <cstdio>
#include <vector>
#include <cuda_runtime.h>
#ifndef STEPB
#define STEPB 136
#endif
#ifndef STAGES
#define STAGES 4
#endif
#ifndef SPLIT
#define SPLIT 2
#endif
#define RB 2176ull
#define ROWS 24576
#define WCH ((STEPB + 14 + 15) / 16)
#define STEPS (RB / STEPB)
__global__ void __launch_bounds__(256, 1) rd(const unsigned char* w, unsigned* sink)
{
    extern __shared__ __align__(128) unsigned char sm[];
    const unsigned tid = threadIdx.x, n0 = blockIdx.y * 64;
    const unsigned s0 = blockIdx.z * STEPS / SPLIT, s1 = (blockIdx.z + 1) * STEPS / SPLIT;
    auto load = [&](unsigned st, unsigned s) {
        unsigned base = (unsigned)__cvta_generic_to_shared(sm + st * 64 * WCH * 16);
        for (unsigned i = tid; i < 64 * WCH; i += 256)
        {
            unsigned r = i / WCH, c = i % WCH;
            const unsigned char* src = (const unsigned char*)(((unsigned long long)(w + (n0 + r) * RB + s * STEPB)) & ~15ull) + c * 16;
            asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(base + i * 16), "l"(src));
        }
    };
    for (int s = 0; s < STAGES - 1; s++) { if (s0 + s < s1) load(s, s0 + s); asm volatile("cp.async.commit_group;\n"); }
    unsigned acc = 0;
    for (unsigned s = s0; s < s1; s++)
    {
        asm volatile("cp.async.wait_group %0;\n" :: "n"(STAGES - 2));
        __syncthreads();
        if (s + STAGES - 1 < s1) load((s - s0 + STAGES - 1) % STAGES, s + STAGES - 1);
        asm volatile("cp.async.commit_group;\n");
        acc += ((unsigned*)(sm + ((s - s0) % STAGES) * 64 * WCH * 16))[tid];
    }
    if (acc == 0x12345678) sink[0] = acc;
}
int main()
{
    const size_t bytes = (size_t)ROWS * RB; const int L = 24;
    std::vector<unsigned char*> w(L); for (auto& p : w) { cudaMalloc(&p, bytes + 64); cudaMemset(p, 1, bytes); }
    unsigned* sink; cudaMalloc(&sink, 4);
    int smem = STAGES * 64 * WCH * 16; cudaFuncSetAttribute(rd, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    dim3 g(1, ROWS / 64, SPLIT);
    cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); float best = 1e9;
    for (int pass = 0; pass < 4; pass++) { cudaEventRecord(a); for (int i = 0; i < 4 * L; i++) rd<<<g, 256, smem>>>(w[i % L], sink); cudaEventRecord(b); cudaEventSynchronize(b);
        float ms; cudaEventElapsedTime(&ms, a, b); best = fminf(best, ms / (4 * L)); }
    printf("STEPB %d STAGES %d SPLIT %d smem %d: %.1f us, %.0f GB/s\n", STEPB, STAGES, SPLIT, smem, best * 1e3, bytes / (best * 1e-3) / 1e9);
}
