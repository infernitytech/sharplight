#include <cstdio>
#include <cstdint>
#ifndef RMUL
#define RMUL 1
#endif
// Each block streams STAGE-byte chunks from an L2-resident buffer into a ring of NST stages in smem. MODE 0: cp.async 16B per thread; MODE 1: cp.async.bulk 160B rows (one per thread for ROWS rows) with mbarrier.
__device__ __forceinline__ unsigned sm(const void* p){ return (unsigned)__cvta_generic_to_shared(p); }
template<int MODE, int NST, int ROWS>
__global__ void __launch_bounds__(256) k(const uint8_t* src, size_t bufBytes, int iters, int* out){
  extern __shared__ __align__(128) uint8_t smem[];
  __shared__ __align__(8) uint64_t bar[NST];
  const int STAGE = ROWS*160;
  unsigned tid=threadIdx.x;
  size_t base = ((size_t)blockIdx.x * 7919 * STAGE) % (bufBytes - (size_t)STAGE*iters % bufBytes - STAGE);
  if(MODE==1 && tid==0){ for(int s=0;s<NST;s++) asm volatile("mbarrier.init.shared.b64 [%0], 1;"::"r"(sm(&bar[s]))); asm volatile("fence.mbarrier_init.release.cluster;"); }
  __syncthreads();
  int acc=0;
  auto issue=[&](int it){ int s=it%NST; const uint8_t* g = src + (base + (size_t)it*STAGE) % (bufBytes-STAGE);
    if(MODE==2){ for(int i=tid;i<STAGE/16;i+=256){ int r=i/10,c=i%10; const uint8_t* gg = src + ((base/2560)*2560 + (size_t)r*2560*RMUL + (size_t)(it%16)*160 + (size_t)(it/16)*2560*256*RMUL) % (bufBytes-2560*256*RMUL) / 16 * 16 + c*16; asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(sm(smem+s*STAGE+i*16)),"l"(gg)); } asm volatile("cp.async.commit_group;"); }
    else if(MODE==0){ for(int i=tid;i<STAGE/16;i+=256) asm volatile("cp.async.cg.shared.global [%0], [%1], 16;"::"r"(sm(smem+s*STAGE+i*16)),"l"(g+i*16)); asm volatile("cp.async.commit_group;"); }
    else { if(tid==0) asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;"::"r"(sm(&bar[s])),"r"(STAGE)); __syncwarp();
      if(tid<ROWS) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], 160, [%2];"::"r"(sm(smem+s*STAGE+tid*160)),"l"(g+tid*160),"r"(sm(&bar[s]))); } };
  for(int it=0;it<NST-1;it++) issue(it);
  for(int it=0;it<iters;it++){
    if(MODE!=1){ asm volatile("cp.async.wait_group %0;"::"n"(NST-2)); }
    else { unsigned ph=(it/NST)&1; unsigned ok=0; while(!ok){ asm volatile("{.reg .pred p; mbarrier.try_wait.parity.shared.b64 p, [%1], %2; selp.u32 %0,1,0,p;}":"=r"(ok):"r"(sm(&bar[it%NST])),"r"(ph)); } }
    __syncthreads();
    acc += smem[(it%NST)*STAGE + tid*4];
    __syncthreads();
    if(it+NST-1<iters) issue(it+NST-1); else if(MODE!=1) asm volatile("cp.async.commit_group;");
  }
  if(acc==123456) *out=acc;
}
template<int MODE,int NST,int ROWS> void run(const uint8_t* src,size_t bytes,int* o,int bps){
  int st=ROWS*160*NST; cudaFuncSetAttribute(k<MODE,NST,ROWS>, cudaFuncAttributeMaxDynamicSharedMemorySize, st);
  int iters=400, blocks=170*bps; k<MODE,NST,ROWS><<<blocks,256,st>>>(src,bytes,10,o);
  cudaEvent_t a,b; cudaEventCreate(&a);cudaEventCreate(&b); cudaEventRecord(a); k<MODE,NST,ROWS><<<blocks,256,st>>>(src,bytes,iters,o); cudaEventRecord(b); cudaEventSynchronize(b);
  float ms; cudaEventElapsedTime(&ms,a,b); cudaError_t e=cudaGetLastError();
  printf("mode %d stages %d stageKB %.1f blocks/SM %d: %.2f TB/s %s\n",MODE,NST,ROWS*160/1024.0,bps,(double)ROWS*160*iters*blocks/ms/1e9, e?cudaGetErrorString(e):"");
}
int main(){ size_t bytes=24<<20; uint8_t* s; cudaMalloc(&s,bytes); cudaMemset(s,1,bytes); int* o; cudaMalloc(&o,4);
  run<0,2,256>(s,bytes,o,1); run<0,3,160>(s,bytes,o,1); run<0,4,128>(s,bytes,o,1); run<0,6,80>(s,bytes,o,1); run<0,2,128>(s,bytes,o,2); run<0,3,96>(s,bytes,o,2);
  run<2,2,256>(s,bytes,o,1); run<2,3,160>(s,bytes,o,1); run<2,4,128>(s,bytes,o,1);
}
