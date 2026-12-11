// #2909: energy per byte read by threads: mode 0 own shared memory, 1 a cluster peer's shared memory (ld.shared::cluster, DSMEM),
// 2 L2-resident global memory (ld.global.cg). 256 threads per CTA, 16-byte loads. usage: rd mode CL seconds
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <chrono>
#include <nvml.h>
#include <cuda_runtime.h>
typedef unsigned u32; typedef unsigned long long u64;
template<int MODE>
__global__ void __launch_bounds__(256) k(const uint4* g, size_t gn, int iters, u32* out)
{
  __shared__ __align__(16) uint4 sm[2048]; // 32 KB
  for (int i = threadIdx.x; i < 2048; i += 256) sm[i] = make_uint4(i, i * 3, i * 5, i * 7);
  u32 peer = 0, base = (u32)__cvta_generic_to_shared(sm);
  if (MODE == 1) { u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); u32 n; asm volatile("mov.u32 %0, %%cluster_nctarank;" : "=r"(n));
    asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(peer) : "r"(base), "r"((r + 1) % n));
    asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
  __syncthreads();
  uint4 a = make_uint4(0, 0, 0, 0);
  size_t goff = ((size_t)blockIdx.x * 4096) % gn;
  for (int it = 0; it < iters; it++) {
#pragma unroll 8
    for (int j = 0; j < 16; j++) {
      int idx = (j * 256 + threadIdx.x + it * 17) & 2047; uint4 v;
      if (MODE == 0) v = sm[idx];
      else if (MODE == 1) asm volatile("ld.shared::cluster.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(peer + idx * 16));
      else v = __ldcg(g + goff + idx);
      a.x ^= v.x; a.y += v.y; a.z ^= v.z; a.w += v.w;
    }
  }
  if (MODE == 1) asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if ((a.x ^ a.y ^ a.z ^ a.w) == 0x12345) *out = 1;
}
int main(int argc, char** argv)
{
  int mode = atoi(argv[1]), CL = atoi(argv[2]); double sec = atof(argv[3]); int blocks = 188 / CL * CL, iters = atoi(getenv("ITERS") ? getenv("ITERS") : "4000");
  size_t gn = (48u << 20) / 16; uint4* g; cudaMalloc(&g, gn * 16); cudaMemset(g, 3, gn * 16); u32* out; cudaMalloc(&out, 4);
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = blocks; cfg.blockDim = 256; cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = mode == 1 ? CL : 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1; cfg.attrs = at; cfg.numAttrs = 1;
  auto go = [&]() { cudaError_t e = mode == 0 ? cudaLaunchKernelEx(&cfg, k<0>, (const uint4*)g, gn, iters, out) : mode == 1 ? cudaLaunchKernelEx(&cfg, k<1>, (const uint4*)g, gn, iters, out) : cudaLaunchKernelEx(&cfg, k<2>, (const uint4*)g, gn, iters, out); if (e) { printf("launch %s\n", cudaGetErrorString(e)); exit(1); } };
  for (int i = 0; i < 3; i++) go(); if (cudaDeviceSynchronize()) { printf("err\n"); return 1; }
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a); go(); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b);
  int n = (int)(sec * 1e3 / ms) + 1; nvmlInit(); nvmlDevice_t nd; nvmlDeviceGetHandleByIndex(0, &nd); u64 e0, e1; nvmlDeviceGetTotalEnergyConsumption(nd, &e0);
  cudaEventRecord(a); for (int i = 0; i < n; i++) go(); cudaEventRecord(b);
  double cs = 0; int cn = 0; while (cudaEventQuery(b) == cudaErrorNotReady) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); u32 c; if (nvmlDeviceGetClockInfo(nd, NVML_CLOCK_SM, &c) == NVML_SUCCESS) { cs += c; cn++; } }
  cudaEventSynchronize(b); nvmlDeviceGetTotalEnergyConsumption(nd, &e1); cudaEventElapsedTime(&ms, a, b);
  double bytes = (double)blocks * iters * 16 * 256 * 16 * n, j = (e1 - e0) / 1e3;
  printf("rd mode %d CL %d: %.0f GB/s, %.1f pJ/B, %.0f W, clk %.0f MHz\n", mode, CL, bytes / (ms / 1e3) / 1e9, j / bytes * 1e12, j / (ms / 1e3), cn ? cs / cn : 0);
}
