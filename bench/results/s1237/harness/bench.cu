// #1237: isolated timing of gemm_fp4_native.cu (KFILE), extension of bench/results/s1176/harness/bench.cu:
// MULTI (2 / 3 members, MULTI_O1 / MULTI_O2), F4_WP (planar weights; same byte count) and a weight ring sized to stream from DRAM
// (COPIES env, default enough copies for >= 384 MB per ring, at least 8).
#define F4N_EPI2(a, b) ((a) / (1.0f + __expf(-(a))) * (b))
#include KFILE
#include <cstdio>
#include <cstdlib>
int main(int argc, char** argv){
  unsigned T = argc>1?atoi(argv[1]):16; int iters = argc>2?atoi(argv[2]):2000;
  size_t xb = (size_t)256*(K)+(1<<20), wb=(size_t)(K/64)*F4_WBB*(size_t)N;
  int mats = 1 + DUAL + (MULTI ? MULTI - 1 : 0);
  int copies = getenv("COPIES") ? atoi(getenv("COPIES")) : (int)((384ull<<20) / (wb * mats) + 1);
  if (copies < 8) copies = 8;
  if (copies > 256) copies = 256;
  unsigned char* x; float* y;
  cudaMalloc(&x,xb); cudaMalloc(&y,(size_t)128*Y_STRIDE*4*3+4096);
  cudaMemset(x,0x22,xb);
  unsigned char** ring = (unsigned char**)malloc(sizeof(void*)*copies*mats);
  for(int c=0;c<copies*mats;c++){ cudaMalloc(&ring[c],wb); cudaMemset(ring[c],0x22+(c%mats),wb);}
  F4nParams p{}; p.x=x; p.y=y; p.T=T;
#if MULTI
  p.y_1=y+(size_t)128*Y_STRIDE;
#if MULTI > 2
  p.y_2=y+(size_t)256*Y_STRIDE;
#endif
#endif
  auto set=[&](int i){ unsigned char** r=ring+(size_t)(i%copies)*mats; p.w=r[0];
#if DUAL
    p.w2=r[1];
#endif
#if MULTI
    p.w_1=r[1];
#if MULTI > 2
    p.w_2=r[2];
#endif
#endif
  };
  size_t smem = F4_STAGES*F4_STAGE_BYTES + (getenv("PAD")?atoi(getenv("PAD")):0);
  cudaFuncSetAttribute(gemm_fp4_native, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  dim3 grid((T+F4_BM-1)/F4_BM, (N+F4_BOUT-1)/F4_BOUT);
  cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
  for(int r=0;r<3;r++){
    for(int i=0;i<50;i++){ set(i); gemm_fp4_native<<<grid,F4_THREADS,smem>>>(p);}
    cudaEventRecord(a);
    for(int i=0;i<iters;i++){ set(i); gemm_fp4_native<<<grid,F4_THREADS,smem>>>(p);}
    cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b);
    printf("%.2f us/launch\n", ms*1e3/iters);
  }
  cudaError_t e=cudaDeviceSynchronize(); if(e) printf("err %s\n", cudaGetErrorString(e));
}
