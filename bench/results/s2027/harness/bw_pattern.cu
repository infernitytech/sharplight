// #2027: read pattern of the decode tiles against plain streaming: 100.7 MB (384 tiles of 64 rows x 4 KB) read as contiguous chunks or as
// rows in column order (128 B of each of R rows per step, as the cp.async ring copies a tile), resident or walked by 170 persistent blocks.
// nvcc -O3 -arch=sm_120 -std=c++17 bw_pattern.cu
#include <cuda_runtime.h>
#include <cstdio>
#define U 8
// mode 0: grid stride. mode 1: each block a contiguous chunk, linear. mode 2: chunk read as rows of ROWB bytes in column order (R rows x 128 B per step).
template <int MODE>
__global__ void rd(const unsigned char* base, size_t bytes, int chunks, unsigned* out, int R)
{
    unsigned acc = 0;
    const int tid = threadIdx.x;
    for (int c = blockIdx.x; c < chunks; c += gridDim.x)
    {
        size_t cb = (bytes / chunks) & ~(size_t)32767;
        const unsigned char* p = base + c * cb;
        if (MODE == 1)
        {
            for (size_t o = tid * 16; o < cb; o += 256 * 16 * U)
            {
                uint4 v[U];
#pragma unroll
                for (int u = 0; u < U; u++) { size_t j = o + u * 4096; if (j >= cb) j = o; asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p + j)); }
#pragma unroll
                for (int u = 0; u < U; u++) acc ^= v[u].x ^ v[u].w;
            }
        }
        else
        {
            // chunk = R rows of rowb bytes; step = 128 B of every row; 256 threads x 16 B = 4 KB = 32 rows x 128 B per load
            size_t rowb = cb / R;
            int steps = rowb / 128;
            for (int s = 0; s < steps; s += U * 32 / R)
            {
                uint4 v[U];
#pragma unroll
                for (int u = 0; u < U; u++) { int idx = tid + u * 256; int r = (idx >> 3) % R; int st = s + (idx >> 3) / R; int ch = idx & 7;
                    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v[u].x), "=r"(v[u].y), "=r"(v[u].z), "=r"(v[u].w) : "l"(p + r * rowb + st * 128 + ch * 16)); }
#pragma unroll
                for (int u = 0; u < U; u++) acc ^= v[u].x ^ v[u].w;
            }
        }
    }
    if (acc == 0x12345678) out[0] = acc;
}
int main()
{
    const int C = 6; size_t bytes = 384ull * 64 * 4096; unsigned char* p[C]; unsigned* out; cudaMalloc(&out, 4);
    for (int i = 0; i < C; i++) { cudaMalloc(&p[i], bytes); cudaMemset(p[i], 1, bytes); }
    cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
    auto run = [&](const char* name, auto k, int grid, int chunks, int R) {
        int reps = 300;
        for (int r = 0; r < 20; r++) k<<<grid, 256>>>(p[r % C], bytes, chunks, out, R);
        cudaEventRecord(e0);
        for (int r = 0; r < reps; r++) k<<<grid, 256>>>(p[r % C], bytes, chunks, out, R);
        cudaEventRecord(e1); cudaEventSynchronize(e1); { cudaError_t er = cudaGetLastError(); if (er) printf("err %s\n", cudaGetErrorString(er)); }
        float ms; cudaEventElapsedTime(&ms, e0, e1);
        printf("%-40s grid %4d chunks %4d R %3d: %.1f us, %.2f TB/s\n", name, grid, chunks, R, ms / reps * 1000, bytes / (ms / reps * 1e-3) / 1e12);
    };
    printf("%.1f MB\n", bytes / 1e6);
    run("grid stride", rd<1>, 170, 170, 0);
    run("contig chunk", rd<1>, 170, 170, 0);
    run("contig chunk", rd<1>, 384, 384, 0);
    run("contig chunk", rd<1>, 170, 384, 0);
    run("contig chunk", rd<1>, 170, 1536, 0);
    run("rows col order R64", rd<2>, 384, 384, 64);
    run("rows col order R32", rd<2>, 384, 384, 32);
    run("rows col order R64 768ch", rd<2>, 768, 768, 32);
    run("rows col order R64 persistent", rd<2>, 170, 384, 64);
    run("rows col order R32 persistent", rd<2>, 170, 768, 32);
}
