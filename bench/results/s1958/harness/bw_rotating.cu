// #1958: read-bandwidth ceiling for cold weights: back-to-back reads over 6 rotating 104 MiB buffers. nvcc -O3 -arch=sm_120 bw_rotating.cu
// Rotating cold read of C copies of MB megabytes, back to back; reports µs per copy and TB/s.
#include <cuda_runtime.h>
#include <cstdio>
#define UNROLL 4
__global__ void rd(const uint4* p, size_t n, unsigned* out)
{
    unsigned acc = 0;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride * UNROLL)
    {
        uint4 v[UNROLL];
#pragma unroll
        for (int u = 0; u < UNROLL; u++) { size_t j = i + u * stride; if (j < n) asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p + j)); else v[u] = make_uint4(0,0,0,0); }
#pragma unroll
        for (int u = 0; u < UNROLL; u++) acc ^= v[u].x ^ v[u].w;
    }
    if (acc == 0x12345678) out[0] = acc;
}
int main()
{
    const int C = 6; size_t bytes = 104u << 20; uint4* p[C]; unsigned* out; cudaMalloc(&out, 4);
    for (int i = 0; i < C; i++) { cudaMalloc(&p[i], bytes); cudaMemset(p[i], 1, bytes); }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    for (int bps : {1, 2, 4, 8}) for (int th : {256, 512}) {
        int reps = 300;
        for (int r = 0; r < 20; r++) rd<<<170 * bps, th>>>(p[r % C], bytes / 16, out);
        cudaEventRecord(e0);
        for (int r = 0; r < reps; r++) rd<<<170 * bps, th>>>(p[r % C], bytes / 16, out);
        cudaEventRecord(e1); cudaEventSynchronize(e1);
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        printf("blocks/SM %d threads %d: %.1f us per 104 MB, %.2f TB/s\n", bps, th, ms / reps * 1000, bytes / (ms / reps * 1e-3) / 1e12);
    }
}
