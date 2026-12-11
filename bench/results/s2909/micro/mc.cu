// #2909: energy per byte of L2 -> shared memory copies on sm_120, per CTA delivering bytes into its shared memory:
// mode 0: every CTA copies its own chunks (cp.async.bulk), mode 1: clusters of CL CTAs, each chunk copied once with .multicast::cluster
// into all CL CTAs (rank i % CL issues chunk i), mode 2: rank i % CL copies chunk i from L2 into its own stage and forwards it to the
// others with cp.async.bulk.shared::cluster.shared::cta (DSMEM). Every CTA of a cluster reads the same chunk sequence.
// usage: mc mode CL chunkKB stages seconds [workingsetMB]
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <chrono>
#include <nvml.h>
#include <cuda_runtime.h>
typedef unsigned u32; typedef unsigned long long u64;
__device__ __forceinline__ u32 sa(const void* p){ return (u32)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void bar_init(u32 b, u32 n){ asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b), "r"(n)); }
__device__ __forceinline__ void bar_wait(u32 b, u32 ph){ asm volatile("{\n .reg .pred p;\n W_%=:\n mbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n @!p bra W_%=;\n}\n" :: "r"(b), "r"(ph) : "memory"); }
__device__ __forceinline__ void bar_expect(u32 b, u32 tx){ asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b), "r"(tx) : "memory"); }
__device__ __forceinline__ void bar_arrive_remote(u32 b, u32 cta){ asm volatile("{\n .reg .b32 r;\n mapa.shared::cluster.u32 r, %0, %1;\n mbarrier.arrive.release.cluster.shared::cluster.b64 _, [r];\n}" :: "r"(b), "r"(cta) : "memory"); }
__device__ __forceinline__ u32 rank(){ u32 r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
__device__ __forceinline__ void cl_sync(){ asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory"); }
template<int MODE>
__global__ void __launch_bounds__(32) k(const char* src, size_t ws, int iters, int chunk, int stages, int CL, u32* out)
{
  extern __shared__ __align__(1024) char sm[];
  __shared__ __align__(8) u64 full[8], empty[8];
  u32 r = MODE ? rank() : 0; int cid = MODE ? blockIdx.x / CL : blockIdx.x;
  if (threadIdx.x == 0) { for (int s = 0; s < stages; s++) { bar_init(sa(&full[s]), 1); bar_init(sa(&empty[s]), MODE ? CL : 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  if (MODE) cl_sync(); else __syncthreads();
  u32 acc = 0;
  if (threadIdx.x == 0) {
    // pipelined: produce chunk i + L (L = stages - 2), consume chunk i (mode 2: forward it to the peers), release chunk i - 1
    size_t nchunks = ws / chunk; u32 mask = (1u << CL) - 1; const int L = stages - 2;
    auto issuer = [&](int j) { return MODE == 0 || (u32)(j % CL) == r; };
    auto produce = [&](int j) {
      if (j >= iters || !issuer(j)) return;
      int s = j % stages; const char* g = src + ((size_t)(cid * 7919 + j) % nchunks) * chunk; u32 dst = sa(sm + s * chunk);
      if (j >= stages) bar_wait(sa(&empty[s]), ((j / stages) - 1) & 1);
      if (MODE == 1) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster [%0], [%1], %2, [%3], %4;" :: "r"(dst), "l"(g), "r"(chunk), "r"(sa(&full[s])), "h"((unsigned short)mask) : "memory");
      else asm volatile("cp.async.bulk.shared::cta.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(dst), "l"(g), "r"(chunk), "r"(sa(&full[s])) : "memory");
    };
    auto release = [&](int j) {
      if (j < 0) return; int s = j % stages;
      if (MODE == 2 && issuer(j)) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");
      if (MODE) bar_arrive_remote(sa(&empty[s]), (u32)(j % CL));
      else asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(sa(&empty[s])) : "memory");
    };
    for (int j = 0; j < L; j++) produce(j);
    for (int i = 0; i < iters; i++) {
      produce(i + L);
      int s = i % stages; u32 dst = sa(sm + s * chunk);
      bar_expect(sa(&full[s]), chunk);
      bar_wait(sa(&full[s]), (i / stages) & 1);
      release(i - 1);
      if (MODE == 2 && issuer(i)) {
        for (u32 p = 0; p < (u32)CL; p++) if (p != r) {
          u32 rd, rb; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rd) : "r"(dst), "r"(p)); asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(rb) : "r"(sa(&full[s])), "r"(p));
          asm volatile("cp.async.bulk.shared::cluster.shared::cta.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(rd), "r"(dst), "r"(chunk), "r"(rb) : "memory");
        }
        asm volatile("cp.async.bulk.commit_group;" ::: "memory");
      }
      acc += *(volatile u32*)(sm + s * chunk + (i & 63) * 4);
    }
    release(iters - 1);
    asm volatile("cp.async.bulk.wait_group 0;" ::: "memory");
  }
  if (MODE) cl_sync();
  if (acc == 0x12345678) *out = acc;
}
int main(int argc, char** argv)
{
  int mode = atoi(argv[1]), CL = atoi(argv[2]), chunk = atoi(argv[3]) * 1024, stages = atoi(argv[4]); double sec = atof(argv[5]);
  size_t ws = (size_t)(argc > 6 ? atoi(argv[6]) : 48) << 20;
  int blocks = atoi(getenv("BLOCKS") ? getenv("BLOCKS") : "188"); blocks = blocks / CL * CL; int iters = atoi(getenv("ITERS") ? getenv("ITERS") : "2000");
  char* src; u32* out; cudaMalloc(&src, ws); cudaMemset(src, 1, ws); cudaMalloc(&out, 4);
  size_t smem = (size_t)chunk * stages;
  void* fn = mode == 0 ? (void*)k<0> : mode == 1 ? (void*)k<1> : (void*)k<2>;
  cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  if (mode) cudaFuncSetAttribute(fn, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {}; cfg.gridDim = blocks; cfg.blockDim = 32; cfg.dynamicSmemBytes = smem;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = mode ? CL : 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  auto go = [&]() { cudaError_t e = mode == 0 ? cudaLaunchKernelEx(&cfg, k<0>, (const char*)src, ws, iters, chunk, stages, CL, out) : mode == 1 ? cudaLaunchKernelEx(&cfg, k<1>, (const char*)src, ws, iters, chunk, stages, CL, out) : cudaLaunchKernelEx(&cfg, k<2>, (const char*)src, ws, iters, chunk, stages, CL, out); if (e) { printf("launch %s\n", cudaGetErrorString(e)); exit(1); } };
  for (int i = 0; i < 3; i++) go();
  cudaError_t e = cudaDeviceSynchronize(); if (e) { printf("err %s\n", cudaGetErrorString(e)); return 1; }
  cudaEvent_t a, b; cudaEventCreate(&a); cudaEventCreate(&b); cudaEventRecord(a); go(); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms, a, b);
  int n = (int)(sec * 1e3 / ms) + 1;
  nvmlInit(); nvmlDevice_t nd; nvmlDeviceGetHandleByIndex(0, &nd); u64 e0, e1; nvmlDeviceGetTotalEnergyConsumption(nd, &e0);
  cudaEventRecord(a); for (int i = 0; i < n; i++) go(); cudaEventRecord(b);
  double cs = 0; int cn = 0; while (cudaEventQuery(b) == cudaErrorNotReady) { std::this_thread::sleep_for(std::chrono::milliseconds(20)); u32 c; if (nvmlDeviceGetClockInfo(nd, NVML_CLOCK_SM, &c) == NVML_SUCCESS) { cs += c; cn++; } }
  cudaEventSynchronize(b); nvmlDeviceGetTotalEnergyConsumption(nd, &e1); cudaEventElapsedTime(&ms, a, b);
  double bytes = (double)blocks * iters * chunk * n; // bytes delivered into shared memory
  double j = (e1 - e0) / 1e3;
  printf("mode %d CL %d chunk %d KB stages %d blocks %d: %.1f us/launch, %.0f GB/s delivered, %.1f pJ/B delivered, %.0f W, clk %.0f MHz\n", mode, CL, chunk / 1024, stages, blocks, ms * 1e3 / n, bytes / (ms / 1e3) / 1e9, j / bytes * 1e12, j / (ms / 1e3), cn ? cs / cn : 0);
}
