// #2361: copy-only model of the int8 GEMM raw ring's Q4Z_G32 weight stream: one block per 128-row tile copies W bytes per row and step
// by cp.async into a STAGES ring (no math). W 80 = one 128-value step (the ring before #2361), 160 = a step pair, 320 = four; row stride
// K / 32 * 20. nvcc -O3 -arch=sm_89 -DW=160 -DSTAGES=3 copy_model.cu -o cp && ./cp 5120 34816   (K, N: gate / up of Qwen3.8-27B)
#include <cstdio>
#include <cuda_runtime.h>
#ifndef W
#define W 80
#endif
#ifndef STAGES
#define STAGES 3
#endif
#define ROWS 128
#define LAYERS 8
__device__ __forceinline__ void cp16(void* s, const void* g){ unsigned a=(unsigned)__cvta_generic_to_shared(s); asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(a),"l"(g)); }
__global__ void __launch_bounds__(256) k(const char* __restrict__ w, long long rb, int steps, unsigned* out){
  extern __shared__ __align__(16) char sm[];
  const char* base = w + (long long)blockIdx.x * ROWS * rb;
  const int CH = (W + 15) / 16; // chunks per row
  auto issue=[&](int s){ char* st = sm + (s % STAGES) * ROWS * CH * 16; for(int c=threadIdx.x;c<ROWS*CH;c+=256){int r=c/CH,j=c%CH; cp16(st+c*16, base + r*rb + (long long)s*W/16*16 + j*16);} asm volatile("cp.async.commit_group;"); };
  for(int s=0;s<STAGES-1;s++) issue(s);
  unsigned acc=0;
  for(int s=0;s<steps;s++){
    if(s+STAGES-1<steps) issue(s+STAGES-1); else asm volatile("cp.async.commit_group;");
    asm volatile("cp.async.wait_group %0;"::"n"(STAGES-1)); __syncthreads();
    acc ^= ((unsigned*)(sm + (s%STAGES)*ROWS*CH*16))[threadIdx.x];
    __syncthreads();
  }
  if(acc==0x1234567) out[0]=acc;
}
int main(int argc,char**argv){
  long long K = argc>1?atoll(argv[1]):5120; int N = argc>2?atoi(argv[2]):34816;
  long long rb = K/32*20; int steps = (int)(K/128 * 80 / W);
  size_t bytes = rb*N; char* w[LAYERS]; for(int l=0;l<LAYERS;l++){cudaMalloc(&w[l],bytes+4096); cudaMemset(w[l],1,bytes);} unsigned*o; cudaMalloc(&o,4);
  int smem = STAGES*ROWS*((W+15)/16)*16; cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  int tiles = N/ROWS; cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b); float best=1e9;
  for(int p=0;p<5;p++){ cudaEventRecord(a); for(int i=0;i<4*LAYERS;i++) k<<<tiles,256,smem>>>(w[i%LAYERS],rb,steps,o); cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b); best=fminf(best,ms/(4*LAYERS)); }
  printf("W=%d stages=%d smem=%d K=%lld N=%d tiles=%d: %.1f us %.0f GB/s %s\n",W,STAGES,smem,K,N,tiles,best*1e3,bytes/best/1e6, cudaGetErrorString(cudaGetLastError()));
}
