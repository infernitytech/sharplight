#define F4N_EPI2(a, b) ((a) / (1.0f + __expf(-(a))) * (b))
#include KFILE
#include <cstdio>
#include <cstdlib>
int main(int argc, char** argv){
  unsigned T = argc>1?atoi(argv[1]):16; int iters = argc>2?atoi(argv[2]):2000;
  size_t xb = (size_t)256*(K)+(1<<20), wb=(size_t)(K/64)*F4_WBB*(size_t)N;
  unsigned char *x,*w,*w2; float* y;
  cudaMalloc(&x,xb); cudaMalloc(&w,wb); cudaMalloc(&w2,wb); cudaMalloc(&y,(size_t)T*Y_STRIDE*4+4096);
  cudaMemset(x,0x22,xb); cudaMemset(w,0x22,wb); cudaMemset(w2,0x23,wb);
  F4nParams p{}; p.x=x; p.w=w; p.y=y; p.T=T;
#if DUAL
  p.w2=w2;
#endif
  size_t smem = F4_STAGES*F4_STAGE_BYTES + (getenv("PAD")?atoi(getenv("PAD")):0);
  cudaFuncSetAttribute(gemm_fp4_native, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  dim3 grid((T+F4_BM-1)/F4_BM, (N+F4_BOUT-1)/F4_BOUT);
  // L2-busting ring of weight copies so each launch streams from DRAM like a real step
  int copies = 8; unsigned char* ring[8][2]; ring[0][0]=w; ring[0][1]=w2;
  for(int c=1;c<copies;c++){ cudaMalloc(&ring[c][0],wb); cudaMalloc(&ring[c][1],wb); cudaMemset(ring[c][0],0x22,wb); cudaMemset(ring[c][1],0x23,wb);}
  cudaEvent_t a,b; cudaEventCreate(&a); cudaEventCreate(&b);
  for(int r=0;r<3;r++){
    for(int i=0;i<50;i++){ p.w=ring[i%copies][0];
#if DUAL
      p.w2=ring[i%copies][1];
#endif
      gemm_fp4_native<<<grid,F4_THREADS,smem>>>(p);}
    cudaEventRecord(a);
    for(int i=0;i<iters;i++){ p.w=ring[i%copies][0];
#if DUAL
      p.w2=ring[i%copies][1];
#endif
      gemm_fp4_native<<<grid,F4_THREADS,smem>>>(p);}
    cudaEventRecord(b); cudaEventSynchronize(b); float ms; cudaEventElapsedTime(&ms,a,b);
    printf("%.2f us/launch\n", ms*1e3/iters);
  }
  cudaError_t e=cudaDeviceSynchronize(); if(e) printf("err %s\n", cudaGetErrorString(e));
}
